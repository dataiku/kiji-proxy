package config

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/dataiku/kiji-proxy/src/backend/paths"
	"github.com/dataiku/kiji-proxy/src/backend/providers"
)

// DefaultForwardProxyPort is the default port for the forward proxy.
// The leading colon is intentional — this is a net.Listen-style address (e.g. ":8080").
const DefaultForwardProxyPort = ":8080"

// DefaultTransparentProxyPort is the default port for the transparent proxy.
// The leading colon is intentional — this is a net.Listen-style address (e.g. ":8081").
const DefaultTransparentProxyPort = ":8081"

// LoggingConfig holds logging configuration options
type LoggingConfig struct {
	LogRequests    bool // Log request content
	LogResponses   bool // Log response content
	LogPIIChanges  bool // Log PII detection and restoration
	LogVerbose     bool // Log detailed PII changes (original vs restored)
	AddProxyNotice bool // Add proxy notice to response content
	DebugMode      bool // Enable debug logging for database operations
}

// DatabaseConfig holds database configuration
type DatabaseConfig struct {
	Path         string // Path to SQLite database file
	CleanupHours int    // Hours after which to cleanup old mappings
}

// Provider config structs
type DefaultProvidersConfig struct {
	OpenAISubpath providers.ProviderType `json:"openai_subpath"`
}

type ProviderConfig struct {
	APIDomain         string            `json:"api_domain"`
	APIKey            string            `json:"api_key"`
	AdditionalHeaders map[string]string `json:"additional_headers"`
}

type ProvidersConfig struct {
	DefaultProvidersConfig  DefaultProvidersConfig `json:"default_providers_config"`
	OpenAIProviderConfig    ProviderConfig         `json:"openai_provider_config"`
	AnthropicProviderConfig ProviderConfig         `json:"anthropic_provider_config"`
	GeminiProviderConfig    ProviderConfig         `json:"gemini_provider_config"`
	MistralProviderConfig   ProviderConfig         `json:"mistral_provider_config"`
	CustomProviderConfig    ProviderConfig         `json:"custom_provider_config"`
}

// Detector type identifiers used in Config.Detectors to select which PII
// detectors run. DetectorTypeONNX is the trained model; DetectorTypeRegex runs
// the user-supplied CustomRegexes.
const (
	DetectorTypeONNX       = "onnx"
	DetectorTypeRegex      = "regex"
	DetectorTypeStructured = "structured"
)

// DefaultDetectors is the detector set used when none is configured.
func DefaultDetectors() []string {
	return []string{DetectorTypeONNX, DetectorTypeRegex}
}

// RegexPatternConfig defines a single named regular expression used by the regex
// detector. Name is emitted as the detected entity type for every match the
// pattern produces; Pattern is a Go (RE2) regular expression.
type RegexPatternConfig struct {
	Name    string `json:"name"`
	Pattern string `json:"pattern"`
}

// ProxyConfig holds transparent proxy configuration
type ProxyConfig struct {
	TransparentEnabled bool   `json:"transparent_enabled"`
	ProxyPort          string `json:"proxy_port"`
	CAPath             string `json:"ca_path"`
	KeyPath            string `json:"key_path"`
	EnablePAC          bool   `json:"enable_pac"` // Enable PAC (Proxy Auto-Config) for automatic system proxy setup
	// DesktopActive is the Electron toggle, set only from
	// KIJI_DESKTOP_TRANSPARENT_PROXY. Nil means no desktop app passed a
	// preference (CLI and server keep following TransparentEnabled).
	// It does not create or remove the proxy; it is the initial intercept
	// flag and whether the system proxy is switched on at startup.
	DesktopActive *bool `json:"-"`
}

// MappingExpirationConfig controls the fixed lifetime of mappings from creation.
// Changing the policy applies to existing mappings as well as new ones.
type MappingExpirationConfig struct {
	TTLSeconds int `json:"ttl_seconds"`
}

const DefaultMappingTTLSeconds = 300
const MaxMappingTTLSeconds = 2147483647

func (c MappingExpirationConfig) Validate() error {
	if c.TTLSeconds < 0 || c.TTLSeconds > MaxMappingTTLSeconds {
		return fmt.Errorf("mapping expiration ttl_seconds must be an integer between 0 and %d", MaxMappingTTLSeconds)
	}
	return nil
}

// UnmarshalJSON supplies the default for an omitted duration and rejects obsolete
// policy fields, so a misspelled setting cannot silently change retention.
func (c *MappingExpirationConfig) UnmarshalJSON(data []byte) error {
	seconds := DefaultMappingTTLSeconds
	decoded := struct {
		TTLSeconds *int `json:"ttl_seconds"`
	}{TTLSeconds: &seconds}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&decoded); err != nil {
		return err
	}
	if decoded.TTLSeconds == nil {
		return fmt.Errorf("mapping expiration ttl_seconds must be an integer")
	}
	c.TTLSeconds = *decoded.TTLSeconds
	return nil
}

// Config holds all configuration for the PII proxy service
type Config struct {
	mappingExpirationExplicit bool
	MappingExpiration         MappingExpirationConfig `json:"mapping_expiration"`
	Providers                 ProvidersConfig         `json:"providers"`
	ProxyPort                 string
	UnixSocketPath            string
	Database                  DatabaseConfig
	Logging                   LoggingConfig
	ONNXModelPath             string
	TokenizerPath             string
	ModelVariant              string // "trained" (full precision) or "quantized" (INT8). Used to derive ONNXModelDirectory when it isn't set.
	ONNXModelDirectory        string // Explicit override; takes precedence over ModelVariant.
	EmbeddedModel             bool   `json:"-"` // Set by main once ONNXModelDirectory holds the model packaged in the binary.
	UIPath                    string
	// ListenHost restricts the TCP listeners (API, transparent proxy, PAC) to one
	// interface, e.g. "192.168.1.10". Empty means all interfaces (the historical
	// default, needed for Docker/server deploys). A loopback value ("127.0.0.1",
	// "localhost" or "::1") means both 127.0.0.1 and [::1]. Set via
	// KIJI_LISTEN_HOST; the desktop app sets it to loopback so a port collision
	// fails with "address already in use" instead of silently sharing the port
	// with another process bound to 127.0.0.1.
	ListenHost string
	// TrustedProxies lists the reverse proxies (IPs or CIDR ranges, e.g.
	// "10.0.0.0/8") allowed to report the real client address in
	// X-Forwarded-For. The per-client API rate limits key on that address when
	// the request comes from one of these peers; otherwise the header is
	// ignored. Empty (the default, and the desktop app) never reads the header.
	// Set via KIJI_TRUSTED_PROXIES as a comma-separated list.
	TrustedProxies []string `json:"trusted_proxies"`
	// ServeUI controls whether the embedded web UI is served on "/". Defaults to
	// true; set the KIJI_SERVE_UI=false env var for an API-only (headless) server.
	ServeUI bool `json:"serve_ui"`
	// BasicAuth optionally guards the admin UI and /api/* admin endpoints with HTTP
	// Basic Auth (server/Linux deployments). See BasicAuthConfig and KIJI_BASIC_AUTH_*.
	BasicAuth BasicAuthConfig `json:"basic_auth"`
	Proxy     ProxyConfig     `json:"Proxy"`
	// Detectors selects which PII detectors run, in order. Recognized values are
	// "onnx", "regex" and "structured". Structured rules are opt-in.
	Detectors []string `json:"detectors"`
	// CustomRegexes seed the default PII profile's regex patterns on first run
	// (when no pii_profiles.json exists yet). Each entry pairs a name (used as
	// the detected entity type) with a regular expression.
	CustomRegexes []RegexPatternConfig `json:"custom_regexes"`
	// DisabledEntities seeds the default PII profile's set of entity labels left
	// UNMASKED on first run. Empty/nil means "mask everything" (fail closed).
	// After that, profiles are managed via pii_profiles.json (see PIIProfiles).
	DisabledEntities []string `json:"disabled_entities"`
}

// BasicAuthConfig optionally guards the admin UI and /api/* admin endpoints with
// HTTP Basic Auth (intended for the Linux/server deployment). It is Active only
// when Enabled is true AND both Username and Password are non-empty. The LLM proxy
// routes, the /api/pii/* endpoints, and the health/version probes are never
// guarded. Populated from the KIJI_BASIC_AUTH_* environment variables.
type BasicAuthConfig struct {
	Enabled  bool   `json:"enabled"`
	Username string `json:"username"`
	Password string `json:"password"`
}

// Active reports whether HTTP Basic Auth should be enforced.
func (b BasicAuthConfig) Active() bool {
	return b.Enabled && b.Username != "" && b.Password != ""
}

// ModelVariantTrained is the full-precision model variant.
const ModelVariantTrained = "trained"

// ModelVariantQuantized is the INT8-quantized model variant.
const ModelVariantQuantized = "quantized"

// ResolveModelDirectory returns the directory the ONNX model files should be loaded from.
// ONNXModelDirectory wins if set; otherwise the directory is derived from ModelVariant
// (defaulting to the trained variant).
func (c *Config) ResolveModelDirectory() string {
	if c.ONNXModelDirectory != "" {
		return c.ONNXModelDirectory
	}
	variant := c.ModelVariant
	if variant == "" {
		variant = ModelVariantTrained
	}
	return filepath.Join("model", variant)
}

// UnmarshalJSON distinguishes an explicit policy from the first-run default.
func (c *Config) UnmarshalJSON(data []byte) error {
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		return fmt.Errorf("config must be a JSON object")
	}
	type plain Config
	decoded := plain(*c)
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return err
	}
	*c = Config(decoded)
	for name, policy := range fields {
		if strings.EqualFold(name, "mapping_expiration") && string(policy) != "null" {
			c.mappingExpirationExplicit = true
		}
	}
	return nil
}

// StartupMappingExpiration applies an explicit config value at startup. When
// omitted, SQLite retains its saved policy (or initializes the default).
func (c *Config) StartupMappingExpiration() *MappingExpirationConfig {
	defaults := MappingExpirationConfig{TTLSeconds: DefaultMappingTTLSeconds}
	if !c.mappingExpirationExplicit && c.MappingExpiration == defaults {
		return nil
	}
	policy := c.MappingExpiration
	return &policy
}

func (c *Config) ValidateConfig() error {
	var errs []string
	if err := c.MappingExpiration.Validate(); err != nil {
		errs = append(errs, err.Error())
	}

	if c.UnixSocketPath == "" {
		// Validate ProxyPort format (":port")
		if err := validatePort(c.ProxyPort, "ProxyPort"); err != nil {
			errs = append(errs, err.Error())
		}
	}

	// Validate ProxyConfig fields
	if err := validatePort(c.Proxy.ProxyPort, "Proxy.ProxyPort"); err != nil {
		errs = append(errs, err.Error())
	}

	// Validate provider configs
	if err := validateProviderConfig(c.Providers.OpenAIProviderConfig, "OpenAI"); err != nil {
		errs = append(errs, err.Error())
	}
	if err := validateProviderConfig(c.Providers.AnthropicProviderConfig, "Anthropic"); err != nil {
		errs = append(errs, err.Error())
	}
	if err := validateProviderConfig(c.Providers.GeminiProviderConfig, "Gemini"); err != nil {
		errs = append(errs, err.Error())
	}
	if err := validateProviderConfig(c.Providers.MistralProviderConfig, "Mistral"); err != nil {
		errs = append(errs, err.Error())
	}
	if err := validateProviderConfig(c.Providers.CustomProviderConfig, "Custom"); err != nil {
		errs = append(errs, err.Error())
	}

	if len(errs) > 0 {
		return errors.New(strings.Join(errs, "; "))
	}
	return nil
}

// ListenAddr combines ListenHost with a ":PORT"-style port into a
// net.Listen address. IPv6 hosts are bracketed ("[::1]:8080").
func (c *Config) ListenAddr(port string) string {
	return JoinListenAddr(c.ListenHost, port)
}

// JoinListenAddr combines a host (may be empty) with a ":PORT" or "PORT" port.
func JoinListenAddr(host, port string) string {
	port = strings.TrimPrefix(port, ":")
	if host == "" {
		return ":" + port
	}
	return net.JoinHostPort(host, port)
}

func validatePort(port string, fieldName string) error {
	if port == "" {
		return fmt.Errorf("%s: port cannot be empty", fieldName)
	}
	portRegex := regexp.MustCompile(`^:\d+$`)
	if !portRegex.MatchString(port) {
		return fmt.Errorf("%s: port must be in format ':PORT' where PORT is numeric (current value: %s)", fieldName, port)
	}
	portNum, err := strconv.Atoi(port[1:])
	if err != nil || portNum < 1 || portNum > 65535 {
		return fmt.Errorf("%s: port must be between 1 and 65535 (current value: %d)", fieldName, portNum)
	}
	return nil
}

func validateProviderConfig(pc ProviderConfig, providerName string) error {
	var errs []string

	if err := validateDomain(pc.APIDomain, fmt.Sprintf("%s.APIDomain", providerName)); err != nil {
		errs = append(errs, err.Error())
	}

	if err := validateAdditionalHeaders(pc.AdditionalHeaders, fmt.Sprintf("%s.AdditionalHeaders", providerName)); err != nil {
		errs = append(errs, err.Error())
	}

	if len(errs) > 0 {
		return errors.New(strings.Join(errs, "; "))
	}
	return nil
}

func validateDomain(domain string, fieldName string) error {
	if domain == "" {
		return fmt.Errorf("%s: domain cannot be empty", fieldName)
	}

	value := strings.TrimSpace(domain)
	if !strings.HasPrefix(value, "http://") && !strings.HasPrefix(value, "https://") {
		value = "//" + value
	}

	parsed, err := url.Parse(value)
	if err != nil || parsed.Host == "" {
		return fmt.Errorf("%s: domain format is invalid (current value: %s)", fieldName, domain)
	}
	if parsed.Scheme != "" && parsed.Scheme != "http" && parsed.Scheme != "https" {
		return fmt.Errorf("%s: domain format is invalid (current value: %s)", fieldName, domain)
	}

	host := parsed.Hostname()
	domainRegex := regexp.MustCompile(`^[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(\.[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*$`)
	if net.ParseIP(host) == nil && !domainRegex.MatchString(host) {
		return fmt.Errorf("%s: domain format is invalid (current value: %s)", fieldName, domain)
	}
	return nil
}

func validateAdditionalHeaders(headers map[string]string, fieldName string) error {
	for name := range headers {
		if name == "" {
			return fmt.Errorf("%s: header name cannot be empty", fieldName)
		}
		if strings.ContainsAny(name, " \t\n\r:") {
			return fmt.Errorf("%s: header name '%s' contains invalid characters", fieldName, name)
		}
	}
	return nil
}

// DefaultConfig returns the default configuration
func DefaultConfig() *Config {
	// Provider parameters
	defaultProvidersConfig := DefaultProvidersConfig{
		OpenAISubpath: providers.ProviderTypeOpenAI,
	}

	defaultOpenAIProviderConfig := ProviderConfig{
		APIDomain:         providers.ProviderAPIDomainOpenAI,
		AdditionalHeaders: map[string]string{},
	}
	defaultAnthropicProviderConfig := ProviderConfig{
		APIDomain:         providers.ProviderAPIDomainAnthropic,
		AdditionalHeaders: map[string]string{},
	}
	defaultGeminiProviderConfig := ProviderConfig{
		APIDomain:         providers.ProviderAPIDomainGemini,
		AdditionalHeaders: map[string]string{},
	}
	defaultMistralProviderConfig := ProviderConfig{
		APIDomain:         providers.ProviderAPIDomainMistral,
		AdditionalHeaders: map[string]string{},
	}
	defaultCustomProviderConfig := ProviderConfig{
		APIDomain:         providers.ProviderAPIDomainCustom,
		AdditionalHeaders: map[string]string{},
	}

	// Application data directory
	appDataDir := paths.AppDataDir()
	caPath := filepath.Join(appDataDir, "certs", "ca.crt")
	keyPath := filepath.Join(appDataDir, "certs", "ca.key")
	dbPath := filepath.Join(appDataDir, "kiji_privacy_proxy.db")

	return &Config{
		MappingExpiration: MappingExpirationConfig{TTLSeconds: DefaultMappingTTLSeconds},
		Providers: ProvidersConfig{
			DefaultProvidersConfig:  defaultProvidersConfig,
			OpenAIProviderConfig:    defaultOpenAIProviderConfig,
			AnthropicProviderConfig: defaultAnthropicProviderConfig,
			GeminiProviderConfig:    defaultGeminiProviderConfig,
			MistralProviderConfig:   defaultMistralProviderConfig,
			CustomProviderConfig:    defaultCustomProviderConfig,
		},
		ProxyPort:          DefaultForwardProxyPort,
		ONNXModelPath:      "",
		TokenizerPath:      "",
		ModelVariant:       ModelVariantTrained,
		ONNXModelDirectory: "",
		UIPath:             "./src/frontend/dist",
		ServeUI:            true,
		// Enabled defaults true so that simply setting a username + password turns
		// Basic Auth on; empty credentials keep it off (Active() == false).
		BasicAuth: BasicAuthConfig{Enabled: true},
		Database: DatabaseConfig{
			Path:         dbPath,
			CleanupHours: 24,
		},
		Logging: LoggingConfig{
			LogRequests:    true,
			LogResponses:   true,
			LogPIIChanges:  true,
			LogVerbose:     true,
			AddProxyNotice: false, // Disabled by default to avoid modifying response content
		},
		Proxy: ProxyConfig{
			TransparentEnabled: true,
			ProxyPort:          DefaultTransparentProxyPort,
			CAPath:             caPath,
			KeyPath:            keyPath,
			EnablePAC:          true, // Enable PAC by default for automatic proxy configuration
		},
		Detectors:        DefaultDetectors(),
		CustomRegexes:    []RegexPatternConfig{},
		DisabledEntities: []string{},
	}
}

// GetInterceptDomains returns the list of intercept domains (as a union of all provider domains)
func (pc ProvidersConfig) GetInterceptDomains() []string {
	domains := []string{
		interceptDomain(pc.AnthropicProviderConfig.APIDomain),
		interceptDomain(pc.OpenAIProviderConfig.APIDomain),
		interceptDomain(pc.GeminiProviderConfig.APIDomain),
		interceptDomain(pc.MistralProviderConfig.APIDomain),
		interceptDomain(pc.CustomProviderConfig.APIDomain),
	}
	// ChatGPT-login Codex talks to chatgpt.com instead of the configured OpenAI
	// API domain, so it must be intercepted explicitly whenever OpenAI is enabled.
	if pc.OpenAIProviderConfig.APIDomain != "" {
		domains = append(domains, "chatgpt.com")
	}
	return domains
}

// GetInterceptPathPrefixes returns, per intercept host, the path prefixes that
// should be intercepted/masked. Hosts absent from the map intercept all paths.
// chatgpt.com serves far more than the Codex completions endpoint (a streaming
// MCP transport, model refresh, telemetry); only the completions path is
// masked — the rest is passed through verbatim so Codex startup isn't broken.
func (pc ProvidersConfig) GetInterceptPathPrefixes() map[string][]string {
	prefixes := map[string][]string{}
	if pc.OpenAIProviderConfig.APIDomain != "" {
		prefixes[providers.ProviderAPIDomainCodex] = []string{providers.ProviderSubpathCodexResponses}
	}
	return prefixes
}

func interceptDomain(apiDomain string) string {
	if apiDomain == "" {
		return ""
	}

	value := apiDomain
	if !strings.HasPrefix(value, "http://") && !strings.HasPrefix(value, "https://") {
		value = "//" + value
	}

	if parsed, err := url.Parse(value); err == nil && parsed.Host != "" {
		return parsed.Hostname()
	}
	return apiDomain
}

// GetLogPIIChanges returns whether to log PII changes
func (lc LoggingConfig) GetLogPIIChanges() bool {
	return lc.LogPIIChanges
}

// GetLogVerbose returns whether to log verbose PII details
func (lc LoggingConfig) GetLogVerbose() bool {
	return lc.LogVerbose
}

// GetLogResponses returns whether to log response content
func (lc LoggingConfig) GetLogResponses() bool {
	return lc.LogResponses
}

// GetAddProxyNotice returns whether to add proxy notice to response content
func (lc LoggingConfig) GetAddProxyNotice() bool {
	return lc.AddProxyNotice
}
