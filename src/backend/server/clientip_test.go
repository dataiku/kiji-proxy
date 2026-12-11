package server

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/dataiku/kiji-proxy/src/backend/config"
	"golang.org/x/time/rate"
)

func TestParseTrustedProxies(t *testing.T) {
	got, err := parseTrustedProxies([]string{" 10.0.0.0/8", "", "192.168.1.5 ", "::1", "::ffff:172.16.0.1", "2001:db8::/32"})
	if err != nil {
		t.Fatalf("parseTrustedProxies: %v", err)
	}
	want := []string{"10.0.0.0/8", "192.168.1.5/32", "::1/128", "172.16.0.1/32", "2001:db8::/32"}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i].String() != want[i] {
			t.Errorf("entry %d = %s, want %s", i, got[i], want[i])
		}
	}

	for _, bad := range []string{"10.0.0.0/33", "not-an-ip", "10.0.0.1:80", "proxy.internal"} {
		if _, err := parseTrustedProxies([]string{bad}); err == nil {
			t.Errorf("parseTrustedProxies(%q) succeeded, want error", bad)
		}
	}
}

// TestParseTrustedProxies_IPv4MappedFormsMatchSamePeer: peers are unmapped
// before matching, so the single-address, /128 and wider mapped forms must all
// normalize to IPv4 and trust the same peer.
func TestParseTrustedProxies_IPv4MappedFormsMatchSamePeer(t *testing.T) {
	forms := map[string]string{
		"::ffff:10.0.0.2":      "10.0.0.2/32",
		"::ffff:10.0.0.2/128":  "10.0.0.2/32",
		"::ffff:10.0.0.0/104":  "10.0.0.0/8",
		"::ffff:10.0.0.99/120": "10.0.0.0/24",
	}
	for entry, want := range forms {
		prefixes, err := parseTrustedProxies([]string{entry})
		if err != nil {
			t.Fatalf("parseTrustedProxies(%q): %v", entry, err)
		}
		if got := prefixes[0].String(); got != want {
			t.Errorf("parseTrustedProxies(%q) = %s, want %s", entry, got, want)
		}
		s := &Server{trustedProxies: prefixes}
		for _, remote := range []string{"10.0.0.2:5000", "[::ffff:10.0.0.2]:5000"} {
			req := httptest.NewRequest(http.MethodGet, "/", nil)
			req.RemoteAddr = remote
			req.Header.Set("X-Forwarded-For", "198.51.100.4")
			if got := s.clientIP(req); got != "198.51.100.4" {
				t.Errorf("trusted %q, peer %s: clientIP = %q, want 198.51.100.4", entry, remote, got)
			}
		}
	}
}

func TestNewServer_RejectsInvalidTrustedProxies(t *testing.T) {
	redirectDataDir(t)
	cfg := config.DefaultConfig()
	cfg.TrustedProxies = []string{"10.0.0.0/99"}
	if _, err := NewServer(cfg, "test"); err == nil || !strings.Contains(err.Error(), "invalid trusted proxy") {
		t.Fatalf("NewServer error = %v, want invalid trusted proxy", err)
	}
}

func TestClientIP_TrustedProxies(t *testing.T) {
	prefixes, err := parseTrustedProxies([]string{"10.0.0.0/8", "::1"})
	if err != nil {
		t.Fatal(err)
	}
	s := &Server{trustedProxies: prefixes}

	cases := []struct {
		name   string
		remote string
		xff    []string // each element is one X-Forwarded-For header line
		want   string
	}{
		{"untrusted peer ignores header", "203.0.113.7:5000", []string{"1.1.1.1"}, "203.0.113.7"},
		{"trusted peer without header keys on proxy", "10.0.0.2:5000", nil, "10.0.0.2"},
		{"trusted peer uses forwarded client", "10.0.0.2:5000", []string{"198.51.100.4"}, "198.51.100.4"},
		{"spoofed left entries are ignored", "10.0.0.2:5000", []string{"1.1.1.1, 198.51.100.4"}, "198.51.100.4"},
		{"trusted hops are skipped", "10.0.0.2:5000", []string{"198.51.100.4, 10.1.2.3"}, "198.51.100.4"},
		{"multiple header lines join in order", "10.0.0.2:5000", []string{"1.1.1.1", "198.51.100.4, 10.1.2.3"}, "198.51.100.4"},
		{"all hops trusted falls back to peer", "10.0.0.2:5000", []string{"10.9.9.9"}, "10.0.0.2"},
		{"garbage hop falls back to peer", "10.0.0.2:5000", []string{"198.51.100.4, bogus"}, "10.0.0.2"},
		{"empty hop falls back to peer", "10.0.0.2:5000", []string{"198.51.100.4,"}, "10.0.0.2"},
		{"ipv4 with port in header", "10.0.0.2:5000", []string{"198.51.100.4:4711"}, "198.51.100.4"},
		{"ipv6 client via ipv6 proxy", "[::1]:5000", []string{"2001:db8::7"}, "2001:db8::7"},
		{"bracketed ipv6 with port in header", "[::1]:5000", []string{"[2001:db8::7]:4711"}, "2001:db8::7"},
		{"v4-mapped client is unmapped", "10.0.0.2:5000", []string{"::ffff:198.51.100.4"}, "198.51.100.4"},
		{"non host:port peer is kept", "@", []string{"198.51.100.4"}, "@"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, "/", nil)
			req.RemoteAddr = tc.remote
			for _, v := range tc.xff {
				req.Header.Add("X-Forwarded-For", v)
			}
			if got := s.clientIP(req); got != tc.want {
				t.Errorf("clientIP = %q, want %q", got, tc.want)
			}
		})
	}
}

// TestHandlePIICheck_RateLimitBehindTrustedProxy is the reverse-proxy case of
// the Linux server: all requests arrive from the proxy's address, yet each real
// client must get its own budget, and a client must not escape its budget by
// putting a fresh address in X-Forwarded-For.
func TestHandlePIICheck_RateLimitBehindTrustedProxy(t *testing.T) {
	s := newTestServer(t, func(c *config.Config) { c.TrustedProxies = []string{"10.0.0.0/8"} })
	const burst = 2
	s.rateLimiter = NewRateLimiter(rate.Every(time.Hour), burst)

	send := func(xff string) int {
		req := httptest.NewRequest(http.MethodPost, "/api/pii/check", strings.NewReader(`{"message":"hi"}`))
		req.RemoteAddr = "10.0.0.2:40000"
		req.Header.Set("X-Forwarded-For", xff)
		rec := httptest.NewRecorder()
		s.handlePIICheck(rec, req)
		return rec.Code
	}

	for i := 0; i < burst; i++ {
		if code := send("198.51.100.4"); code != http.StatusOK {
			t.Fatalf("request %d within the burst: status = %d, want 200", i, code)
		}
	}
	// The proxy appends the real client on the right; a spoofed left entry must
	// not buy a new budget.
	if code := send("203.0.113.99, 198.51.100.4"); code != http.StatusTooManyRequests {
		t.Errorf("spoofed X-Forwarded-For from an exhausted client: status = %d, want 429", code)
	}
	if code := send("198.51.100.5"); code != http.StatusOK {
		t.Errorf("different client behind the same proxy: status = %d, want 200", code)
	}
}
