package server

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"io/fs"
	"log"
	"net"
	"net/http"
	"net/netip"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/dataiku/kiji-proxy/src/backend/config"
	"github.com/dataiku/kiji-proxy/src/backend/paths"
	"github.com/dataiku/kiji-proxy/src/backend/providers"
	"github.com/dataiku/kiji-proxy/src/backend/proxy"
	"github.com/dataiku/kiji-proxy/src/backend/telemetry"
	"golang.org/x/time/rate"
)

const responseFieldSuccess = "success"
const responseFieldEnabled = "enabled"

// RateLimiter manages rate limiting for API endpoints
type RateLimiter struct {
	visitors map[string]*rate.Limiter
	mu       sync.RWMutex
	rate     rate.Limit
	burst    int
}

// NewRateLimiter creates a new rate limiter
func NewRateLimiter(r rate.Limit, b int) *RateLimiter {
	return &RateLimiter{
		visitors: make(map[string]*rate.Limiter),
		rate:     r,
		burst:    b,
	}
}

// GetLimiter returns the rate limiter for a given IP
func (rl *RateLimiter) GetLimiter(ip string) *rate.Limiter {
	rl.mu.Lock()
	defer rl.mu.Unlock()

	limiter, exists := rl.visitors[ip]
	if !exists {
		limiter = rate.NewLimiter(rl.rate, rl.burst)
		rl.visitors[ip] = limiter
	}

	return limiter
}

// CleanupOldVisitors removes old entries periodically
func (rl *RateLimiter) CleanupOldVisitors() {
	ticker := time.NewTicker(5 * time.Minute)
	go func() {
		for range ticker.C {
			rl.mu.Lock()
			// Clear all visitors to prevent memory leak
			rl.visitors = make(map[string]*rate.Limiter)
			rl.mu.Unlock()
		}
	}()
}

// systemProxyControl configures the OS auto-proxy. *proxy.SystemProxyManager
// implements it; tests can substitute a fake.
type systemProxyControl interface {
	Enable() error
	Disable() error
	Enabled() bool
}

// Server represents the HTTP server
type Server struct {
	piiSettingsMu           sync.Mutex
	config                  *config.Config
	handler                 *proxy.Handler
	transparentProxy        *proxy.TransparentProxy
	transparentServer       *http.Server
	pacServer               *proxy.PACServer
	systemProxyManager      systemProxyControl
	uiFS                    fs.FS
	modelFS                 fs.FS
	rateLimiter             *RateLimiter
	trustedProxies          []netip.Prefix // peers whose X-Forwarded-For is believed; see clientIP
	version                 string
	startedAt               time.Time // process start; basis for the reported uptime
	transparentProxyEnabled bool
	transparentProxyMu      sync.RWMutex
}

// uptimeSeconds reports how long the server has been running, as a whole-second
// delta between now and the recorded start time.
func (s *Server) uptimeSeconds() int64 {
	return int64(time.Since(s.startedAt).Seconds())
}

// initialTransparentProxyEnabled is the intercept flag at process start.
// A desktop preference wins over the CLI default so the settings toggle and
// the backend agree on launch. It does not decide whether the proxy exists.
func initialTransparentProxyEnabled(cfg *config.Config) bool {
	if cfg.Proxy.DesktopActive != nil {
		return *cfg.Proxy.DesktopActive
	}
	return cfg.Proxy.TransparentEnabled
}

// NewServer creates a new server instance
func NewServer(cfg *config.Config, version string) (*Server, error) {
	trustedProxies, err := parseTrustedProxies(cfg.TrustedProxies)
	if err != nil {
		return nil, err
	}

	// Initialize PII mapping with database support

	handler, err := proxy.NewHandler(cfg)
	if err != nil {
		return nil, fmt.Errorf("failed to create proxy handler: %w", err)
	}

	// Create transparent proxy if enabled (reuse the existing handler)
	var transparentProxy *proxy.TransparentProxy
	if cfg.Proxy.TransparentEnabled {
		transparentProxy, err = proxy.NewTransparentProxyFromConfig(cfg, handler)
		if err != nil {
			return nil, fmt.Errorf("failed to create transparent proxy: %w", err)
		}
	}

	// Create rate limiter: 10 requests per second, burst of 20
	rateLimiter := NewRateLimiter(10, 20)
	rateLimiter.CleanupOldVisitors()

	// Create PAC server if enabled
	var pacServer *proxy.PACServer
	var systemProxyManager *proxy.SystemProxyManager
	if cfg.Proxy.TransparentEnabled && cfg.Proxy.EnablePAC {
		pacServer = proxy.NewPACServer(cfg.Providers.GetInterceptDomains(), cfg.Proxy.ProxyPort, cfg.ListenHost, listenTCP)
		systemProxyManager = proxy.NewSystemProxyManager("http://127.0.0.1:9090/proxy.pac")
	}

	s := &Server{
		config:                  cfg,
		handler:                 handler,
		transparentProxy:        transparentProxy,
		pacServer:               pacServer,
		systemProxyManager:      systemProxyManager,
		rateLimiter:             rateLimiter,
		trustedProxies:          trustedProxies,
		version:                 version,
		startedAt:               time.Now(),
		transparentProxyEnabled: initialTransparentProxyEnabled(cfg),
	}

	// Wire up the enabled check function to the transparent proxy
	if transparentProxy != nil {
		transparentProxy.SetEnabledFunc(s.IsTransparentProxyEnabled)
	}

	return s, nil
}

// NewServerWithEmbedded creates a new server instance with embedded filesystems
func NewServerWithEmbedded(cfg *config.Config, uiFS, modelFS fs.FS, version string) (*Server, error) {
	trustedProxies, err := parseTrustedProxies(cfg.TrustedProxies)
	if err != nil {
		return nil, err
	}

	handler, err := proxy.NewHandler(cfg)
	if err != nil {
		return nil, fmt.Errorf("failed to create proxy handler: %w", err)
	}

	// Create transparent proxy if enabled (reuse the existing handler)
	var transparentProxy *proxy.TransparentProxy
	if cfg.Proxy.TransparentEnabled {
		transparentProxy, err = proxy.NewTransparentProxyFromConfig(cfg, handler)
		if err != nil {
			return nil, fmt.Errorf("failed to create transparent proxy: %w", err)
		}
	}

	// Create rate limiter: 10 requests per second, burst of 20
	rateLimiter := NewRateLimiter(10, 20)
	rateLimiter.CleanupOldVisitors()

	// Create PAC server if enabled
	var pacServer *proxy.PACServer
	var systemProxyManager *proxy.SystemProxyManager
	if cfg.Proxy.TransparentEnabled && cfg.Proxy.EnablePAC {
		pacServer = proxy.NewPACServer(cfg.Providers.GetInterceptDomains(), cfg.Proxy.ProxyPort, cfg.ListenHost, listenTCP)
		systemProxyManager = proxy.NewSystemProxyManager("http://127.0.0.1:9090/proxy.pac")
	}

	s := &Server{
		config:                  cfg,
		handler:                 handler,
		transparentProxy:        transparentProxy,
		pacServer:               pacServer,
		systemProxyManager:      systemProxyManager,
		uiFS:                    uiFS,
		modelFS:                 modelFS,
		rateLimiter:             rateLimiter,
		trustedProxies:          trustedProxies,
		version:                 version,
		startedAt:               time.Now(),
		transparentProxyEnabled: initialTransparentProxyEnabled(cfg),
	}

	// Wire up the enabled check function to the transparent proxy
	if transparentProxy != nil {
		transparentProxy.SetEnabledFunc(s.IsTransparentProxyEnabled)
	}

	return s, nil
}

// Start starts the HTTP server
func (s *Server) Start() error {
	if s.config.UnixSocketPath != "" {
		log.Printf("Starting Kiji Privacy Proxy service on Unix socket %s", s.config.UnixSocketPath)
	} else {
		log.Printf("Starting Kiji Privacy Proxy service on port %s", s.config.ProxyPort)
	}
	log.Printf("Forward OpenAI requests to: %s", s.config.Providers.OpenAIProviderConfig.APIDomain)
	log.Printf("Forward Anthropic requests to: %s", s.config.Providers.AnthropicProviderConfig.APIDomain)
	log.Printf("Forward Gemini requests to: %s", s.config.Providers.GeminiProviderConfig.APIDomain)
	log.Printf("Forward Mistral requests to: %s", s.config.Providers.MistralProviderConfig.APIDomain)
	log.Printf("Forward Custom Provider requests to: %s", s.config.Providers.CustomProviderConfig.APIDomain)

	if s.handler != nil {
		log.Println("PII detection enabled with ONNX model detector")
	}

	log.Printf("Using SQLite database at %s", s.config.Database.Path)

	// Bind every TCP port up front, before touching system proxy settings. If
	// another process holds a port we fail here with "address already in use",
	// and the system proxy is never pointed at a server we don't run.
	var mainListener net.Listener
	if s.config.UnixSocketPath == "" {
		l, err := listenTCP(s.config.ListenHost, s.config.ProxyPort)
		if err != nil {
			return err
		}
		mainListener = l
	}
	var transparentListener net.Listener
	if s.transparentProxy != nil {
		l, err := listenTCP(s.config.ListenHost, s.transparentProxyPort())
		if err != nil {
			if mainListener != nil {
				_ = mainListener.Close()
			}
			return err
		}
		transparentListener = l
	}

	// Start PAC server if enabled
	if s.pacServer != nil {
		pacListener, pacErr := s.pacServer.Listen()
		if pacErr != nil {
			// The PAC port is taken: serving nothing and enabling the system
			// proxy would hand the OS someone else's PAC file. Skip both; the
			// proxy itself still works via HTTP(S)_PROXY.
			log.Printf("⚠️  Warning: PAC server could not start, system proxy not configured: %v", pacErr)
		} else {
			go func() {
				if err := s.pacServer.Serve(pacListener); err != nil && err != http.ErrServerClosed {
					log.Printf("PAC server failed: %v", err)
				}
			}()
		}
	}
	if s.pacServer != nil && s.pacServer.Listening() && s.IsTransparentProxyEnabled() {
		// Configure system proxy (macOS only, needs an administrator account)
		if err := s.systemProxyManager.Enable(); err != nil {
			log.Printf("⚠️  Warning: Failed to enable system proxy: %v", err)
			log.Printf("⚠️  Set HTTP_PROXY manually instead:")
			log.Printf("    export HTTP_PROXY=http://127.0.0.1%s", s.config.Proxy.ProxyPort)
			log.Printf("    export HTTPS_PROXY=http://127.0.0.1%s", s.config.Proxy.ProxyPort)
		} else {
			log.Printf("✅ System proxy configured successfully")
			log.Printf("📡 Traffic to %v will be automatically routed through proxy", s.config.Providers.GetInterceptDomains())
			log.Printf("🔐 Make sure you've installed the CA certificate for HTTPS interception")
		}
	} else if s.pacServer != nil && s.pacServer.Listening() && !s.IsTransparentProxyEnabled() {
		log.Printf("Transparent proxy is off; system proxy left unchanged")
	}

	// Start transparent proxy if enabled
	if transparentListener != nil {
		go s.startTransparentProxy(transparentListener)
	}

	// Add admin endpoints (e.g. health check, logs, certs, etc.)
	mux := http.NewServeMux()
	mux.HandleFunc("/api/health", s.healthCheck)
	mux.HandleFunc("/api/version", s.versionHandler)
	mux.HandleFunc("/api/auth/status", s.authStatusHandler)
	mux.HandleFunc("/api/logs", s.logsHandler)
	mux.HandleFunc("/api/mappings", s.mappingsHandler)
	mux.HandleFunc("/api/mappings/unmask", s.unmaskHandler)
	mux.HandleFunc("/api/stats", s.statsHandler)

	// Deprecated: bare admin paths, kept only for backwards compatibility with
	// already-installed Chrome extensions and older clients that predate the
	// /api/* convention. All first-party callers now use the /api/* routes
	// above. TODO: remove these aliases once existing extensions have migrated.
	mux.HandleFunc("/health", s.healthCheck)
	mux.HandleFunc("/version", s.versionHandler)
	mux.HandleFunc("/logs", s.logsHandler)
	mux.HandleFunc("/mappings", s.mappingsHandler)
	mux.HandleFunc("/stats", s.statsHandler)

	mux.HandleFunc("/api/model/security", s.handleModelSecurity)
	mux.HandleFunc("/api/model/reload", s.handleModelReload)
	mux.HandleFunc("/api/model/info", s.handleModelInfo)
	mux.HandleFunc("/api/proxy/ca-cert", s.handleCACert)
	mux.HandleFunc("/api/proxy/transparent/toggle", s.handleTransparentProxyToggle)
	mux.HandleFunc("/api/pii/check", s.handlePIICheck)
	mux.HandleFunc("/api/pii/entities", s.handlePIIEntities)
	mux.HandleFunc(piiProfilesPath, s.handlePIIProfiles)
	mux.HandleFunc(piiProfilesPath+"/", s.handlePIIProfiles)
	mux.HandleFunc("/api/pii/mapping-expiration", s.handleMappingExpiration)

	// Dashboard API
	mux.HandleFunc("/api/dashboard", s.dashboardHandler)

	// Add provider endpoints
	mux.Handle(providers.ProviderSubpathOpenAI, s.handler) // same as Mistral
	mux.Handle(providers.ProviderSubpathAnthropic, s.handler)
	mux.Handle(providers.ProviderSubpathGemini+"/{path...}", s.handler)

	// Serve UI files with cache-busting headers. Gated by config.ServeUI
	// (KIJI_SERVE_UI=false) so the Linux build can run API-only/headless; when
	// disabled, no "/" handler is registered and the UI paths return 404.
	switch {
	case !s.config.ServeUI:
		log.Println("[DEBUG] UI serving disabled (KIJI_SERVE_UI=false); not registering \"/\" handler")
	case s.uiFS != nil:
		log.Println("[DEBUG] Using embedded UI filesystem")

		// List root contents of embedded FS
		entries, err := fs.ReadDir(s.uiFS, ".")
		if err != nil {
			log.Printf("[DEBUG] Failed to read embedded FS root: %v", err)
		} else {
			log.Printf("[DEBUG] Embedded FS root contains %d entries:", len(entries))
			for i, entry := range entries {
				if i < 10 { // Show first 10
					log.Printf("[DEBUG]   - %s (dir: %v)", entry.Name(), entry.IsDir())
				}
			}
		}

		// Use embedded filesystem - need to strip the "frontend/dist/" prefix
		// The embedded files are at "frontend/dist/" but we want to serve them at "/"
		subFS, err := fs.Sub(s.uiFS, "frontend/dist")
		if err != nil {
			log.Printf("[DEBUG] Failed to create sub-filesystem from 'frontend/dist': %v", err)
			log.Println("[DEBUG] Trying alternative path 'dist'...")

			// Try just "dist" without "frontend/" prefix
			subFS, err = fs.Sub(s.uiFS, "dist")
			if err != nil {
				log.Printf("[DEBUG] Failed to create sub-filesystem from 'dist': %v", err)
				log.Println("[DEBUG] Serving from root of embedded FS")
				// Fallback to regular embedded filesystem
				uiFS := http.FileServer(http.FS(s.uiFS))
				mux.Handle("/", s.noCacheMiddleware(uiFS))
			} else {
				log.Println("[DEBUG] Successfully created sub-filesystem from 'dist'")
				uiFS := http.FileServer(http.FS(subFS))
				mux.Handle("/", s.noCacheMiddleware(uiFS))
			}
		} else {
			log.Println("[DEBUG] Successfully created sub-filesystem from 'frontend/dist'")
			uiFS := http.FileServer(http.FS(subFS))
			mux.Handle("/", s.noCacheMiddleware(uiFS))
		}
	default:
		log.Println("[DEBUG] Using filesystem UI path:", s.config.UIPath)
		// Use file system
		uiFS := http.FileServer(http.Dir(s.config.UIPath))
		mux.Handle("/", s.noCacheMiddleware(uiFS))
	}

	// Optionally guard the UI + /api/* admin endpoints with HTTP Basic Auth. When
	// inactive the mux is used as-is, so behavior is unchanged for the desktop build.
	var rootHandler http.Handler = mux
	if s.config.BasicAuth.Active() {
		rootHandler = s.basicAuthMiddleware(mux)
	}

	// Report panics in any HTTP handler to telemetry (when enabled) before the
	// request is aborted. Repanic is on inside the middleware, so net/http's own
	// per-connection recovery still runs and the server stays up as before.
	rootHandler = telemetry.HTTPMiddleware(rootHandler)

	// Create server with timeout configuration
	server := &http.Server{
		Handler:      rootHandler,
		ReadTimeout:  15 * time.Second,
		WriteTimeout: 15 * time.Second,
		IdleTimeout:  60 * time.Second,
	}

	return serveHTTP(server, mainListener, s.config.UnixSocketPath)
}

// serveHTTP serves on the pre-bound TCP listener, or on a Unix socket when
// socketPath is set (listener is nil then).
func serveHTTP(server *http.Server, listener net.Listener, socketPath string) error {
	if socketPath == "" {
		return server.Serve(listener)
	}

	if err := os.Remove(socketPath); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("remove stale Unix socket %s: %w", socketPath, err)
	}

	listener, err := net.Listen("unix", socketPath)
	if err != nil {
		return fmt.Errorf("listen on Unix socket %s: %w", socketPath, err)
	}
	defer os.Remove(socketPath)

	if err := os.Chmod(socketPath, 0600); err != nil {
		_ = listener.Close()
		return fmt.Errorf("set Unix socket permissions on %s: %w", socketPath, err)
	}

	return server.Serve(listener)
}

// transparentProxyPort returns the configured transparent proxy port.
func (s *Server) transparentProxyPort() string {
	if s.config.Proxy.ProxyPort == "" {
		return config.DefaultForwardProxyPort
	}
	return s.config.Proxy.ProxyPort
}

// startTransparentProxy serves the transparent proxy on a listener bound in Start.
func (s *Server) startTransparentProxy(listener net.Listener) {
	log.Printf("Starting transparent proxy on %s", listenAddrs(listener))
	log.Printf("Intercepting domains: %v", s.config.Providers.GetInterceptDomains())
	log.Printf("CA certificate path: %s", s.config.Proxy.CAPath)

	// Create custom handler that routes based on request method. Admin/data
	// endpoints are guarded by transparentAdminAuthMiddleware.
	handler := s.transparentAdminAuthMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// CONNECT requests go to transparent proxy
		if r.Method == http.MethodConnect {
			s.transparentProxy.ServeHTTP(w, r)
			return
		}

		// PII profile endpoints carry the profile id in the path.
		if isPIIProfilesPath(r.URL.Path) {
			s.handlePIIProfiles(w, r)
			return
		}

		// Route API endpoints. Bare paths are deprecated aliases kept for
		// backwards compatibility; see the main mux registration above.
		switch r.URL.Path {
		case "/api/logs", "/logs":
			s.logsHandler(w, r)
		case "/api/health", "/health":
			s.healthCheck(w, r)
		case "/api/version", "/version":
			s.versionHandler(w, r)
		case "/api/mappings", "/mappings":
			s.mappingsHandler(w, r)
		case "/api/mappings/unmask":
			s.unmaskHandler(w, r)
		case "/api/stats", "/stats":
			s.statsHandler(w, r)
		case "/api/dashboard":
			s.dashboardHandler(w, r)
		case "/api/model/security":
			s.handleModelSecurity(w, r)
		case "/api/proxy/ca-cert":
			s.handleCACert(w, r)
		case "/api/pii/check":
			s.handlePIICheck(w, r)
		case "/api/pii/entities":
			s.handlePIIEntities(w, r)
		case "/api/pii/mapping-expiration":
			s.handleMappingExpiration(w, r)
		default:
			// All other HTTP/HTTPS requests go to transparent proxy
			s.transparentProxy.ServeHTTP(w, r)
		}
	}))

	s.transparentServer = &http.Server{
		Handler:      handler,
		ReadTimeout:  30 * time.Second,
		WriteTimeout: 30 * time.Second,
		IdleTimeout:  120 * time.Second,
	}

	if err := s.transparentServer.Serve(listener); err != nil && err != http.ErrServerClosed {
		// Close restores the system proxy settings; log.Fatalf alone would exit
		// with the OS still routing traffic to a proxy that is gone.
		log.Printf("Transparent proxy failed: %v", err)
		_ = s.Close()
		os.Exit(1)
	}
}

// healthCheck provides a simple health check endpoint
func (s *Server) healthCheck(w http.ResponseWriter, r *http.Request) {
	// Add CORS headers
	s.corsHandler(w, r)

	// Check model health
	modelHealthy := s.handler.IsModelHealthy()

	status := "healthy"
	httpStatus := http.StatusOK

	if !modelHealthy {
		status = "unhealthy"
		httpStatus = http.StatusServiceUnavailable
	}

	response := map[string]interface{}{
		"status":         status,
		"service":        "Kiji Privacy Proxy Service",
		"model_healthy":  modelHealthy,
		"uptime_seconds": s.uptimeSeconds(),
		// pid lets the desktop app confirm it reached the backend it spawned,
		// not another process that happens to answer on the same port.
		"pid": os.Getpid(),
	}

	if !modelHealthy {
		if err := s.handler.GetModelError(); err != nil {
			response["model_error"] = err.Error()
		}
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(httpStatus)
	if err := json.NewEncoder(w).Encode(response); err != nil {
		log.Printf("Failed to write health check response: %v", err)
	}
}

// versionHandler provides version information endpoint
func (s *Server) versionHandler(w http.ResponseWriter, r *http.Request) {
	// Add CORS headers
	s.corsHandler(w, r)

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)

	response := map[string]string{
		"version": s.version,
		"service": "Kiji Privacy Proxy",
	}

	if err := json.NewEncoder(w).Encode(response); err != nil {
		log.Printf("Failed to write version response: %v", err)
	}
}

// authStatusHandler reports whether HTTP Basic Auth is configured (a username
// and password are set and enabled). The web UI uses this as its admin signal:
// whoever set the credentials and can load the gated UI is the admin. It exposes
// ONLY this boolean — never the username/password — and stays reachable without
// Basic Auth (see basicAuthPublicExact) so the UI can query it before/without
// authenticating.
func (s *Server) authStatusHandler(w http.ResponseWriter, r *http.Request) {
	// Add CORS headers
	s.corsHandler(w, r)

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)

	response := map[string]bool{
		"basicAuthActive": s.config.BasicAuth.Active(),
	}

	if err := json.NewEncoder(w).Encode(response); err != nil {
		log.Printf("Failed to write auth status response: %v", err)
	}
}

// corsHandler adds CORS headers to the response
func (s *Server) corsHandler(w http.ResponseWriter, r *http.Request) {
	origin := r.Header.Get("Origin")
	if origin == "" {
		// If no origin header (e.g., Electron/file:// requests), allow all
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Credentials", "false")
	} else {
		// For requests with origin, echo it back (allows credentials)
		w.Header().Set("Access-Control-Allow-Origin", origin)
		w.Header().Set("Access-Control-Allow-Credentials", "true")
	}

	w.Header().Set("Access-Control-Allow-Methods", "POST, OPTIONS, GET, PUT, DELETE")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-OpenAI-API-Key, X-Kiji-Source, X-Kiji-Profile")
	w.Header().Set("Access-Control-Max-Age", "3600")
}

// logsHandler provides the logs endpoint for retrieving and clearing log entries
func (s *Server) logsHandler(w http.ResponseWriter, r *http.Request) {
	// Apply rate limiting
	ip := s.clientIP(r)
	limiter := s.rateLimiter.GetLimiter(ip)
	if !limiter.Allow() {
		http.Error(w, "Rate limit exceeded. Please try again later.", http.StatusTooManyRequests)
		return
	}

	// Handle CORS preflight OPTIONS request
	if r.Method == http.MethodOptions {
		s.corsHandler(w, r)
		w.WriteHeader(http.StatusOK)
		return
	}

	// Add CORS headers to all responses
	s.corsHandler(w, r)

	// Route based on HTTP method
	switch r.Method {
	case http.MethodGet:
		// Delegate to the handler's HandleLogs method
		s.handler.HandleLogs(w, r)
	case http.MethodDelete:
		// Delegate to the handler's HandleClearLogs method
		s.handler.HandleClearLogs(w, r)
	default:
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
	}
}

// mappingsHandler provides the mappings endpoint for managing PII mappings
func (s *Server) mappingsHandler(w http.ResponseWriter, r *http.Request) {
	// Apply rate limiting
	ip := s.clientIP(r)
	limiter := s.rateLimiter.GetLimiter(ip)
	if !limiter.Allow() {
		http.Error(w, "Rate limit exceeded. Please try again later.", http.StatusTooManyRequests)
		return
	}

	// Handle CORS preflight OPTIONS request
	if r.Method == http.MethodOptions {
		s.corsHandler(w, r)
		w.WriteHeader(http.StatusOK)
		return
	}

	// Add CORS headers to all responses
	s.corsHandler(w, r)

	// Route based on HTTP method
	switch r.Method {
	case http.MethodGet:
		// Delegate to the handler's HandleMappings method
		s.handler.HandleMappings(w, r)
	case http.MethodDelete:
		// With an ?id=<id> param, delete a single mapping; otherwise clear all.
		if r.URL.Query().Get("id") != "" {
			s.handler.HandleDeleteMapping(w, r)
		} else {
			s.handler.HandleClearMappings(w, r)
		}
	default:
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
	}
}

// unmaskHandler provides the unmask endpoint for resolving masked (dummy)
// values back to the original PII. POST only; see Handler.HandleUnmask.
func (s *Server) unmaskHandler(w http.ResponseWriter, r *http.Request) {
	// Apply rate limiting
	ip := s.clientIP(r)
	limiter := s.rateLimiter.GetLimiter(ip)
	if !limiter.Allow() {
		http.Error(w, "Rate limit exceeded. Please try again later.", http.StatusTooManyRequests)
		return
	}

	// Handle CORS preflight OPTIONS request
	if r.Method == http.MethodOptions {
		s.corsHandler(w, r)
		w.WriteHeader(http.StatusOK)
		return
	}

	// Add CORS headers to all responses
	s.corsHandler(w, r)

	// POST only: masked values travel in the body, never in the URL, so the
	// dummies (and by extension the originals) don't end up in access logs.
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	s.handler.HandleUnmask(w, r)
}

// statsHandler provides the stats endpoint for retrieving statistics
func (s *Server) statsHandler(w http.ResponseWriter, r *http.Request) {
	// Apply rate limiting
	ip := s.clientIP(r)
	limiter := s.rateLimiter.GetLimiter(ip)
	if !limiter.Allow() {
		http.Error(w, "Rate limit exceeded. Please try again later.", http.StatusTooManyRequests)
		return
	}

	// Handle CORS preflight OPTIONS request
	if r.Method == http.MethodOptions {
		s.corsHandler(w, r)
		w.WriteHeader(http.StatusOK)
		return
	}

	// Add CORS headers to all responses
	s.corsHandler(w, r)

	// Only allow GET requests
	if r.Method != http.MethodGet {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	// Delegate to the handler's HandleStats method
	s.handler.HandleStats(w, r)
}

func (s *Server) handleModelSecurity(w http.ResponseWriter, r *http.Request) {
	// Read the manifest from the directory the model manager actually loaded (it
	// tracks hot reloads), falling back to the configured directory if the manager
	// hasn't reported one. Reading the static config path here would report the
	// original model's manifest after a reload pointed at a different directory.
	modelDir := s.config.ResolveModelDirectory()
	if dir, ok := s.handler.GetModelInfo()["directory"].(string); ok && dir != "" {
		modelDir = dir
	}
	manifestPath := filepath.Join(modelDir, "model_manifest.json")
	data, err := os.ReadFile(manifestPath) // #nosec G304 — path derived from validated config/model manager

	if err != nil {
		http.Error(w, "Model manifest not found", http.StatusNotFound)
		return
	}

	var manifest map[string]interface{}
	if err := json.Unmarshal(data, &manifest); err != nil {
		http.Error(w, "Invalid manifest", http.StatusInternalServerError)
		return
	}

	// Extract hashes.sha256 defensively: a manifest without a "hashes" object (or
	// without a string sha256) must not panic the handler.
	var sha256 interface{}
	if hashes, ok := manifest["hashes"].(map[string]interface{}); ok {
		sha256 = hashes["sha256"]
	}

	response := map[string]interface{}{
		"hash":     sha256,
		"manifest": manifest,
	}

	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(response); err != nil {
		http.Error(w, "Failed to encode response", http.StatusInternalServerError)
		return
	}
}

// PIICheckRequest represents the request body for PII checking
type PIICheckRequest struct {
	Message string `json:"message"`
	// Site is the hostname of the page that triggered the check (e.g.
	// "chatgpt.com"). Recorded as the "model" column in /logs so calls from
	// different AI providers are distinguishable in the UI.
	Site string `json:"site,omitempty"`
	// Profile is the id of the PII profile to apply; empty uses the default.
	Profile string `json:"profile,omitempty"`
}

// DetectedEntity represents a single detected PII entity with its label and
// character span in the original input. Exposed so evaluation harnesses can
// compute per-label precision/recall without re-running a detector.
type DetectedEntity struct {
	Label      string  `json:"label"`
	Original   string  `json:"original"`
	Start      int     `json:"start"`
	End        int     `json:"end"`
	Confidence float64 `json:"confidence"`
}

// PIICheckResponse represents the response for PII checking
type PIICheckResponse struct {
	MaskedMessage    string            `json:"masked_message"`
	Entities         map[string]string `json:"entities"`
	DetectedEntities []DetectedEntity  `json:"detected_entities"`
	PIIFound         bool              `json:"pii_found"`
}

// handlePIICheck checks a message for PII and returns masked version with entities
func (s *Server) handlePIICheck(w http.ResponseWriter, r *http.Request) {
	// Apply rate limiting
	ip := s.clientIP(r)
	limiter := s.rateLimiter.GetLimiter(ip)
	if !limiter.Allow() {
		http.Error(w, "Rate limit exceeded. Please try again later.", http.StatusTooManyRequests)
		return
	}

	// Handle CORS preflight OPTIONS request
	if r.Method == http.MethodOptions {
		s.corsHandler(w, r)
		w.WriteHeader(http.StatusOK)
		return
	}

	// Add CORS headers to all responses
	s.corsHandler(w, r)

	// Only allow POST requests
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	// Parse request body
	var req PIICheckRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	if req.Message == "" {
		http.Error(w, "Message field is required", http.StatusBadRequest)
		return
	}

	profile, err := s.handler.ResolveProfile(req.Profile)
	if err != nil {
		proxy.WriteUnknownProfileError(w, err)
		return
	}

	// Mask + persist request_original / request_masked so the call appears in /logs.
	maskedText, maskedToOriginal, entities, err := s.handler.MaskPIIInTextWithLogging(r.Context(), req.Message, req.Site, profile)
	if err != nil {
		http.Error(w, "Failed to acquire or read mappings", http.StatusServiceUnavailable)
		return
	}

	// masked -> original map (consumed by UI)
	entityDetails := make(map[string]string)
	for masked, original := range maskedToOriginal {
		entityDetails[masked] = original
	}

	// detected_entities carries per-entity labels and spans so evaluators can
	// score detection against a labeled dataset. The chrome extension derives
	// its masked->label lookup from this to render the entity type column.
	detected := make([]DetectedEntity, 0, len(entities))
	for _, e := range entities {
		detected = append(detected, DetectedEntity{
			Label:      e.Label,
			Original:   e.Text,
			Start:      e.StartPos,
			End:        e.EndPos,
			Confidence: e.Confidence,
		})
	}

	response := PIICheckResponse{
		MaskedMessage:    maskedText,
		Entities:         entityDetails,
		DetectedEntities: detected,
		PIIFound:         len(entities) > 0,
	}

	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(response); err != nil {
		log.Printf("Failed to encode PII check response: %v", err)
		http.Error(w, "Failed to encode response", http.StatusInternalServerError)
	}
}

// handleTransparentProxyToggle handles POST /api/proxy/transparent/toggle requests
func (s *Server) handleTransparentProxyToggle(w http.ResponseWriter, r *http.Request) {
	s.corsHandler(w, r)

	if r.Method == http.MethodOptions {
		return
	}

	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req struct {
		Enabled bool `json:"enabled"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request", http.StatusBadRequest)
		return
	}

	s.transparentProxyMu.Lock()
	s.transparentProxyEnabled = req.Enabled
	s.transparentProxyMu.Unlock()

	log.Printf("Transparent proxy toggled: enabled=%v", req.Enabled)
	// The flag alone only switches MITM vs passthrough. The system proxy
	// (PAC) stays pointed at us until something turns it off, which is why
	// the toggle used to look off while the OS proxy was still on.
	s.syncSystemProxy(req.Enabled)

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	response := map[string]interface{}{
		responseFieldSuccess: true,
		responseFieldEnabled: req.Enabled,
	}
	if err := json.NewEncoder(w).Encode(response); err != nil {
		log.Printf("Failed to encode response: %v", err)
	}
}

// syncSystemProxy applies the toggle to the OS auto-proxy. Enable is skipped
// when the PAC server is not listening, so we never point the OS at a PAC
// file we are not serving. Disable is a no-op unless this process turned the
// auto-proxy on.
func (s *Server) syncSystemProxy(enabled bool) {
	if s.systemProxyManager == nil {
		return
	}
	if !enabled {
		if err := s.systemProxyManager.Disable(); err != nil {
			log.Printf("⚠️  Warning: Failed to disable system proxy: %v", err)
		}
		return
	}
	if s.pacServer == nil || !s.pacServer.Listening() {
		log.Printf("⚠️  Warning: transparent proxy enabled but PAC server is not listening; system proxy not configured")
		return
	}
	if err := s.systemProxyManager.Enable(); err != nil {
		log.Printf("⚠️  Warning: Failed to enable system proxy: %v", err)
	}
}

// IsTransparentProxyEnabled returns whether the transparent proxy is currently enabled
func (s *Server) IsTransparentProxyEnabled() bool {
	s.transparentProxyMu.RLock()
	defer s.transparentProxyMu.RUnlock()
	return s.transparentProxyEnabled
}

// handleCACert returns the CA certificate for installation
func (s *Server) handleCACert(w http.ResponseWriter, r *http.Request) {
	if s.transparentProxy == nil {
		http.Error(w, "Transparent proxy not enabled", http.StatusServiceUnavailable)
		return
	}

	// Get CA certificate from the transparent proxy's cert manager
	// We need to access the cert manager - for now, read from disk
	caPath := s.config.Proxy.CAPath
	if caPath == "" {
		caPath = filepath.Join(paths.AppDataDir(), "certs", "ca.crt")
	}

	data, err := os.ReadFile(caPath)
	if err != nil {
		http.Error(w, "CA certificate not found. Start the transparent proxy first to generate it.", http.StatusNotFound)
		return
	}

	w.Header().Set("Content-Type", "application/x-pem-file")
	w.Header().Set("Content-Disposition", "attachment; filename=kiji-proxy-ca-cert.pem")
	w.WriteHeader(http.StatusOK)
	if _, err := w.Write(data); err != nil {
		log.Printf("Failed to write CA certificate: %v", err)
	}
}

// handleModelReload handles POST /api/model/reload requests
func (s *Server) handleModelReload(w http.ResponseWriter, r *http.Request) {
	s.corsHandler(w, r)

	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req struct {
		Directory string `json:"directory"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request", http.StatusBadRequest)
		return
	}

	if req.Directory == "" {
		http.Error(w, "Directory is required", http.StatusBadRequest)
		return
	}

	// Trigger model reload via handler
	if err := s.handler.ReloadModel(req.Directory); err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		response := map[string]interface{}{
			responseFieldSuccess: false,
			"error":              err.Error(),
		}
		if err := json.NewEncoder(w).Encode(response); err != nil {
			log.Printf("Failed to encode error response: %v", err)
		}
		return
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	response := map[string]interface{}{
		responseFieldSuccess: true,
		"message":            "Model reloaded successfully",
		"directory":          req.Directory,
	}
	if err := json.NewEncoder(w).Encode(response); err != nil {
		log.Printf("Failed to encode success response: %v", err)
	}
}

// handleModelInfo handles GET /api/model/info requests
func (s *Server) handleModelInfo(w http.ResponseWriter, r *http.Request) {
	s.corsHandler(w, r)

	if r.Method != http.MethodGet {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	info := s.handler.GetModelInfo()

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	if err := json.NewEncoder(w).Encode(info); err != nil {
		log.Printf("Failed to encode model info response: %v", err)
	}
}

// StartWithErrorHandling starts the server with proper error handling.
//
// Start blocks in ListenAndServe, so a signal to stop would otherwise kill the
// proxy without ever running Close(). That matters on macOS:
// Start() enables the system auto-proxy (PAC at localhost:9090) and only
// Close() tears it back down, so an abrupt exit leaves the machine pointed at a
// dead PAC server. Install a signal handler that runs the same cleanup as Close
// before exiting.
func (s *Server) StartWithErrorHandling() {
	sigCh := make(chan os.Signal, 1)
	notifyStop(sigCh)
	go func() {
		sig := <-sigCh
		// The program reading our output may already be gone. Don't let the log
		// lines below kill the process before the cleanup is done.
		signal.Ignore(syscall.SIGPIPE)
		log.Printf("Received signal %v, shutting down and restoring system proxy...", sig)
		if err := s.Close(); err != nil {
			log.Printf("Warning: Error during shutdown cleanup: %v", err)
		}
		os.Exit(0)
	}()

	if err := s.Start(); err != nil {
		// Start binds every port before configuring the system proxy, so a bind
		// failure needs no cleanup; a later serve error does (Close restores
		// the system proxy).
		if s.systemProxyManager != nil && s.systemProxyManager.Enabled() {
			_ = s.Close()
		}
		log.Fatalf("Failed to start server: %v", err)
	}
}

// notifyStop relays the signals that should stop Kiji to c. A closing terminal
// window sends SIGHUP. Kiji keeps ignoring it when started with nohup.
func notifyStop(c chan<- os.Signal) {
	signal.Notify(c, syscall.SIGTERM, syscall.SIGINT)
	if !signal.Ignored(syscall.SIGHUP) {
		signal.Notify(c, syscall.SIGHUP)
	}
}

// basicAuthPublicPrefixes and basicAuthPublicExact list the request paths that
// stay reachable WITHOUT Basic Auth even when it is enabled: the LLM proxy routes
// (they carry their own provider API keys), the /api/pii/* endpoints (used by the
// Chrome extension / API clients; PII profile changes are the exception, see
// isPIIProfileMutation), and the lightweight health/version probes used by load
// balancers (including their deprecated bare aliases).
var basicAuthPublicPrefixes = []string{"/v1/", "/v1beta/", "/api/pii/"}
var basicAuthPublicExact = map[string]bool{
	"/api/health": true, "/api/version": true, "/health": true, "/version": true,
	"/api/auth/status": true,
}

// isBasicAuthPublicPath reports whether p is exempt from Basic Auth.
func isBasicAuthPublicPath(p string) bool {
	if basicAuthPublicExact[p] {
		return true
	}
	for _, prefix := range basicAuthPublicPrefixes {
		if strings.HasPrefix(p, prefix) {
			return true
		}
	}
	return false
}

// isTransparentAdminProtectedPath reports whether p is an admin/data endpoint
// served by the transparent proxy that must require Basic Auth. It is the set of
// admin cases in startTransparentProxy's router minus the always-open
// health/version probes and the /api/pii/* endpoints (handled via the default
// pass-through and isBasicAuthPublicPath on the main server).
func isTransparentAdminProtectedPath(p string) bool {
	switch p {
	case "/api/logs", "/logs",
		"/api/mappings", "/mappings",
		"/api/mappings/unmask",
		"/api/stats", "/stats",
		"/api/dashboard",
		"/api/model/security",
		"/api/proxy/ca-cert":
		return true
	}
	return false
}

// validBasicAuth compares the request's Basic Auth credentials against the
// configured ones in constant time (sha256 first so differing lengths don't leak
// via timing).
func (s *Server) validBasicAuth(r *http.Request) bool {
	user, pass, ok := r.BasicAuth()
	if !ok {
		return false
	}
	wantUser := sha256.Sum256([]byte(s.config.BasicAuth.Username))
	wantPass := sha256.Sum256([]byte(s.config.BasicAuth.Password))
	gotUser := sha256.Sum256([]byte(user))
	gotPass := sha256.Sum256([]byte(pass))
	return subtle.ConstantTimeCompare(gotUser[:], wantUser[:]) == 1 &&
		subtle.ConstantTimeCompare(gotPass[:], wantPass[:]) == 1
}

// writeBasicAuthChallenge sends a 401 with a WWW-Authenticate header so browsers
// prompt for credentials.
func writeBasicAuthChallenge(w http.ResponseWriter) {
	w.Header().Set("WWW-Authenticate", `Basic realm="Kiji Privacy Proxy", charset="UTF-8"`)
	http.Error(w, "Unauthorized", http.StatusUnauthorized)
}

// basicAuthMiddleware guards every request EXCEPT the public proxy/health/pii
// paths (default-deny). It wraps the main mux, whose only non-admin routes are the
// provider proxy subpaths, so the UI ("/") and the /api/* admin endpoints end up
// protected.
func (s *Server) basicAuthMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		public := isBasicAuthPublicPath(r.URL.Path) && !isPIIProfileMutation(r)
		if public || s.validBasicAuth(r) {
			next.ServeHTTP(w, r)
			return
		}
		writeBasicAuthChallenge(w)
	})
}

// transparentAdminAuthMiddleware guards the transparent proxy's admin/data
// endpoints with Basic Auth when enabled (default-allow). CONNECT and the proxy
// pass-through stay open, so only the explicitly-listed admin paths are
// challenged.
func (s *Server) transparentAdminAuthMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		protected := isTransparentAdminProtectedPath(r.URL.Path) || isPIIProfileMutation(r)
		if s.config.BasicAuth.Active() && protected && !s.validBasicAuth(r) {
			writeBasicAuthChallenge(w)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// noCacheMiddleware adds headers to prevent caching and logs requests
func (s *Server) noCacheMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		log.Printf("📁 Static file request: %s", r.URL.Path)

		// Set proper Content-Type based on file extension
		path := r.URL.Path
		switch {
		case path == "/" || path == "/index.html":
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
		case filepath.Ext(path) == ".css":
			w.Header().Set("Content-Type", "text/css; charset=utf-8")
		case filepath.Ext(path) == ".js":
			w.Header().Set("Content-Type", "application/javascript; charset=utf-8")
		}

		// Add no-cache headers
		w.Header().Set("Cache-Control", "no-cache, no-store, must-revalidate")
		w.Header().Set("Pragma", "no-cache")
		w.Header().Set("Expires", "0")

		next.ServeHTTP(w, r)
	})
}

// Close closes the server and cleans up resources
func (s *Server) Close() error {
	// Disable system proxy configuration (a no-op unless this run enabled it)
	if s.systemProxyManager != nil {
		if err := s.systemProxyManager.Disable(); err != nil {
			log.Printf("Warning: Failed to disable system proxy: %v", err)
		}
	}

	// Shutdown PAC server
	if s.pacServer != nil {
		if err := s.pacServer.Shutdown(); err != nil {
			log.Printf("Warning: Failed to shutdown PAC server: %v", err)
		}
	}

	// Shutdown transparent proxy server
	if s.transparentServer != nil {
		if err := s.transparentServer.Close(); err != nil {
			log.Printf("Warning: Failed to close transparent server: %v", err)
		}
	}

	if s.handler != nil {
		return s.handler.Close()
	}
	return nil
}
